"""Summarize recorded, operator-started Z1 high approaches without opening devices."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

if __package__:
    from .twin.path_mpc import JointLead, LEAD_MM
    from .twin.payload import tcp_from_encoders
else:
    from twin.path_mpc import JointLead, LEAD_MM
    from twin.payload import tcp_from_encoders


def position(degrees):
    q = np.asarray(degrees, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("需要七轴实测角或参考角")
    return 1000*tcp_from_encoders(np.deg2rad(q))[:3, 3]


def attempts(events):
    """Ignore unconfirmed previews and distinguish explicit hold from automatic stop."""
    run = None
    for entry in events:
        kind = entry["kind"]
        if kind == "pick_started" and entry.get("phase") == "hover" and entry.get("operator_confirmed"):
            if run:
                yield run
            run = dict(start=entry["time"],start_mm=position(entry["start_deg"]).tolist(),
                       end_mm=position(entry["target_deg"]).tolist(),samples=[],outcome="缺少结束事件")
        elif run and kind == "telemetry" and entry.get("pick_phase") == "hover":
            q, ref = entry.get("measured_deg"), entry.get("command_deg")
            if q is None or ref is None:
                continue
            actual, reference = position(q), position(ref)
            error = np.subtract(ref[:6],q[:6])
            idx = int(np.argmax(abs(error)))
            tracked = entry.get("hover_tracking") or {}
            envelope = JointLead(np.deg2rad(q),actual).bound_mm(np.deg2rad(ref))
            motors = entry.get("motors") or {}
            run["samples"].append(dict(
                elapsed_s=round(entry["time"]-run["start"],3),
                z_mm=round(float(actual[2]),3),rise_mm=round(float(actual[2]-run["start_mm"][2]),3),
                lead_mm=round(float(np.linalg.norm(actual-reference)),3),
                independent_lead_mm=round(envelope,3),would_wait=envelope>=LEAD_MM,
                j3_tau_nm=motors["tau_nm"][2] if motors.get("tau_nm") else None,
                j3_deg=q[2],j3_ref_deg=ref[2],axis=f"J{idx+1}",error_deg=round(float(error[idx]),4),
                xy_drift_mm=(entry.get("pick_evidence") or {}).get("xy_drift_mm"),
                rate=tracked.get("rate"),goal_distance_mm=round(float(np.linalg.norm(actual-run["end_mm"])),3)))
        elif run:
            if kind == "pick_stopped":
                run["outcome"] = entry["reason"]
                run["tracking_at_stop"] = entry.get("tracking")
            elif kind == "pick_phase" and entry.get("phase") == "hover":
                run["outcome"] = "到达空载高位"
            elif kind == "message" and entry.get("message") == "已请求低层保持当前位置":
                run["outcome"] = "操作员请求保持"
            elif kind != "closed":
                continue
            run["duration_s"] = round(entry["time"]-run["start"],3)
            yield run
            run = None
    if run:
        yield run


def review_scene(entry):
    """Recalculate two hypothetical geometric paths. No station or actuator API."""
    if __package__:
        from .pick_evidence import unique_cube
        from .pick_path import PickPose, plan_high_hover, plan_route
        from .twin.language import Decision
    else:
        from pick_evidence import unique_cube
        from pick_path import PickPose, plan_high_hover, plan_route
        from twin.language import Decision
    case = dict(epoch=entry["epoch"],origin_deg=entry.get("measured_deg"))
    try:
        scene = entry.get("scene")
        item = unique_cube(scene)
        pose = PickPose.camera_estimate(item)
        position(case["origin_deg"])
    except (KeyError,TypeError,ValueError) as exc:
        return dict(case,error=str(exc))
    case.update(cube_id=item["id"],estimated_bottom_mm_yaw=pose.numbers())
    obstacles = [o for o in scene["objects"] if o["instance_id"]!=item["instance_id"]]
    for role,planner,cycles in (("above",plan_high_hover,0),("hold",plan_route,2)):
        try:
            decision = Decision(role,item["instance_id"],cycles=cycles)
            route = planner(pose,item,decision,np.deg2rad(case["origin_deg"]),obstacles)
            report = route.report()
            if cycles:
                down = next(s for s in route.segments if s.name=="descend")
                report["descent_z_mm"] = round(float(down.xyz[-1,2]*1000),3)
            case[role] = dict(valid=True,**report)
        except (ValueError,RuntimeError) as exc:
            case[role] = dict(valid=False,error=str(exc))
    return case


def summary(run):
    rows = run["samples"]
    info = {k:v for k,v in run.items() if k!="samples"}
    if rows:
        info.update(peak_independent_mm=max(s["independent_lead_mm"] for s in rows),
                    would_wait=any(s["would_wait"] for s in rows),
                    j3_change_deg=round(rows[-1]["j3_deg"]-rows[0]["j3_deg"],4),
                    j3_span_deg=round(float(np.ptp([s["j3_deg"] for s in rows])),4),
                    last_distance_mm=rows[-1]["goal_distance_mm"])
    return dict(info,samples=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,help="保存每次启动的低频遥测 CSV 和整轮统计")
    parser.add_argument("--paths",action="store_true",help="对每个历史画面输入计算高位及夹取往返的静态路径")
    args = parser.parse_args()
    if args.paths and not args.out:
        parser.error("--paths 需要 --out 输出目录")
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
    for path in args.logs:
        report = dict(source=path.name,hardware_commands=0,dynamics_steps=0,
                      reviewed=False,lead_budget_mm=LEAD_MM,attempts=[])
        with path.open(encoding="utf-8") as stream:
            for index,run in enumerate(attempts(json.loads(line) for line in stream if line.strip()),1):
                report["attempts"].append(summary(run))
                samples = run["samples"]
                name = f"{path.stem}-{index}"
                print(name,datetime.fromtimestamp(run["start"]).strftime("%H:%M:%S"),
                      run.get("duration_s","?"),"s",run["outcome"])
                if not samples:
                    continue
                print("  最后一次遥测",samples[-1])
                if args.out:
                    with (args.out/f"{name}.csv").open("x",newline="",encoding="utf-8") as output:
                        writer = csv.DictWriter(output,fieldnames=samples[0])
                        writer.writeheader()
                        writer.writerows(samples)
        if args.paths:
            report["cases"] = []
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    if entry["kind"]=="scene_input":
                        case = review_scene(entry)
                        report["cases"].append(case)
                        print("画面",case["epoch"],case.get("error") or
                              [case[k].get("error","通过") for k in ("above","hold")],flush=True)
        if args.out:
            with (args.out/f"{path.stem}-review.json").open("x",encoding="utf-8") as output:
                json.dump(report,output,indent=2,ensure_ascii=False,allow_nan=False)
                output.write("\n")


if __name__ == "__main__":
    main()
